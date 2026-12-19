import sqlite3

con = sqlite3.connect(r'C:\Users\Kelly\Desktop\Projects\swarm_agora\agora.db')
for t in ('authority', 'wallets', 'transactions'):
    print(f"--- {t} ---")
    cur = con.execute(f'SELECT * FROM {t}')
    cols = [d[0] for d in cur.description]
    print(cols)
    for row in cur.fetchall():
        print(row)
