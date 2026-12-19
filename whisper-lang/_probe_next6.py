import sqlite3

con = sqlite3.connect(r'C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db')
cur = con.execute("SELECT id, title, status, assigned_lead FROM bounties WHERE status='OPEN' AND (assigned_lead IS NULL OR assigned_lead='') ORDER BY points DESC LIMIT 10")
print(cur.fetchall())
