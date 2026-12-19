import sqlite3

con = sqlite3.connect(r'C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db')
cur = con.execute('SELECT * FROM authority')
for row in cur.fetchall():
    print(row)
