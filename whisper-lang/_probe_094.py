import sqlite3

con = sqlite3.connect(r"C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db")
cur = con.execute(
    "SELECT id, title, description FROM bounties WHERE id='WHISP2-094'"
)
row = cur.fetchone()
print("ID:", row[0])
print("Title:", row[1])
print("Description:", row[2])
