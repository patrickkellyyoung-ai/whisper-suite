import sqlite3

con = sqlite3.connect(r'C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db')
cur = con.execute("SELECT sql FROM sqlite_master WHERE name='authority'")
print(cur.fetchone())
