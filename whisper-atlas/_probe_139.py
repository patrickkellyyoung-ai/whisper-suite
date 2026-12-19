import sqlite3

con = sqlite3.connect(r'C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db')
cur = con.execute("SELECT id, title, description FROM bounties WHERE id='ATLAS3-139-R2'")
row = cur.fetchone()
print("ID:", row[0])
print("Title:", row[1])
print("Description:", row[2])
