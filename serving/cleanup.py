"""Delete the verification endpoint and confirm it is gone.  python3 serving/cleanup.py --profile <p> --endpoint <name>"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dbx  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--profile", required=True)
p.add_argument("--endpoint", required=True)
a = p.parse_args()
st, r = dbx.rest(a.profile, "DELETE", f"/api/2.0/serving-endpoints/{a.endpoint}")
print("delete", st, str(r)[:200])
for _ in range(20):
    st, _r = dbx.rest(a.profile, "GET", f"/api/2.0/serving-endpoints/{a.endpoint}")
    if st == 404:
        print("confirmed deleted")
        sys.exit(0)
    time.sleep(15)
print("endpoint still exists")
sys.exit(1)
