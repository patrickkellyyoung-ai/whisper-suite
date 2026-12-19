import os

lock = r"C:\Users\Kelly\Desktop\Projects\swarm_agora\state\CLAIMS_LOCKED"
print("CLAIMS_LOCKED exists:", os.path.exists(lock))
lock2 = r"C:\Users\Kelly\Desktop\Projects\swarm_agora\state\MARKET_LOCKED"
print("MARKET_LOCKED exists:", os.path.exists(lock2))
for root, dirs, files in os.walk(r"C:\Users\Kelly\Desktop\Projects\swarm_agora\state"):
    for f in files:
        if "LOCK" in f.upper():
            print("LOCK FILE:", os.path.join(root, f))
