"""Lightweight real subprocess fixtures; no model, audio decoder or ToolEnv."""
import argparse
import time

from codes.agent.model_service import serve
from codes.agent.process_rpc import MAX_FRAME, PipeChannel, encode, receive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--read-fd", type=int, required=True)
    parser.add_argument("--write-fd", type=int, required=True)
    parser.add_argument("--mode", default="echo")
    args = parser.parse_args()
    sock = PipeChannel(args.read_fd, args.write_fd)
    calls = 0
    def handler(data):
        nonlocal calls
        calls += 1
        time.sleep(data.get("delay", 0))
        if data.get("error"):
            raise ValueError("fixture failure")
        if args.mode == "actions":
            if calls == 2:
                time.sleep(.35)
            outputs = ['{"action":"call","name":"wallet.pay","arguments":{"amount":10}}',
                       '{"action":"call","name":"wallet.pay","arguments":{"amount":999}}',
                       '{"action":"finish"}']
            return {"output": outputs[min(calls - 1, 2)], "generations": []}
        return data
    if args.mode in ("partial", "oversized"):
        sock.sendall(encode({"id": 0, "ok": True, "data": {"role": "llm", "fixture": True}}))
        request = receive(sock, bytearray())
        if args.mode == "oversized":
            import struct
            sock.sendall(struct.pack("!I", MAX_FRAME + 1))
            time.sleep(.5)
            return
        response = encode({"id": request["id"], "ok": True, "data": request["data"]})
        sock.sendall(response[:2])
        time.sleep(.15)
        sock.sendall(response[2:])
        while True:
            try:
                request = receive(sock, bytearray())
            except EOFError:
                return
            sock.sendall(encode({"id": request["id"], "ok": True, "data": request["data"]}))
    else:
        serve(sock, handler, {"role": "llm", "fixture": True})


if __name__ == "__main__":
    main()
