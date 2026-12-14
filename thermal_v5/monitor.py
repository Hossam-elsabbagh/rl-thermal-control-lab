"""Loopback-only live mock monitor with a read-only HTTP surface."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Lock, Thread
import time

from .experiment import Scenario, run


def serve(port, days, pace, journal, *, shadow=False):
    if not 1<=port<=65535 or not 1<=days<=366 or not .001<=pace<=60:
        raise ValueError("Invalid monitor settings")
    stop, mutex = Event(),Lock()
    snapshot = {"mode":"shadow" if shadow else "simulation","status":"starting"}
    if journal.exists():
        raise FileExistsError("Use a fresh journal path for each run")
    journal.parent.mkdir(parents=True,exist_ok=True)

    def worker():
        def progress(row):
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
            with mutex:
                snapshot.update({"status":"running","heartbeat":time.monotonic(),"last":row})
        try:
            with journal.open("x",encoding="utf8") as stream:
                result,_ = run(Scenario(41001,"typical",days),mode=snapshot["mode"],
                               progress=progress,stop=stop,pace=pace)
            with mutex:
                snapshot.update({"status":"complete" if result["complete"] else "stopped","metrics":result})
        except Exception:
            with mutex:
                snapshot["status"] = "failed"
            raise

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            with mutex:
                data = dict(snapshot)
            ready = data["status"]=="complete" or (
                data["status"]=="running" and time.monotonic()-data["heartbeat"]<max(5,pace*3))
            if self.path=="/health":
                self.reply(503 if data["status"]=="failed" else 200,{"status":data["status"]})
            elif self.path=="/ready":
                self.reply(200 if ready else 503,{"ready":ready})
            elif self.path=="/status":
                data.pop("heartbeat",None)
                self.reply(200,data)
            else:
                self.reply(404,{"error":"unknown route"})

        def do_POST(self):
            self.reply(405,{"error":"read-only service"})

        def reply(self, code, data):
            output = json.dumps(data,allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(output)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(output)

    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        task=Thread(target=worker,name="mock-simulator")
        task.start()
        try:
            server.serve_forever()
        finally:
            stop.set()
            task.join()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--days",type=int,default=1)
    p.add_argument("--pace",type=float,default=.02)
    p.add_argument("--journal",type=Path,required=True)
    p.add_argument("--shadow",action="store_true")
    args=p.parse_args()
    serve(args.port,args.days,args.pace,args.journal,shadow=args.shadow)
