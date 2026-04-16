# Schema validation for MBO parquet files — last confirmed working 2026-04-03
import sys, os
_sp = os.path.join(sys.prefix, "Lib", "site-packages")
if _sp not in sys.path:
    sys.path.insert(0, _sp)

import pyarrow.parquet as pq

# Check MBO schema
t = pq.read_table(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\he\he_mbo_2025-06.parquet")
print("MBO columns:", t.column_names)
print("MBO rows:", t.num_rows)
print()

# Check snapshot schema
t2 = pq.read_table(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\he\he_snapshots_2025-06.parquet")
print("Snapshot columns:", t2.column_names)
print("Snapshot rows:", t2.num_rows)
print()

# Check trades schema
t3 = pq.read_table(r"C:\Users\ttbea\OneDrive\Desktop\MBO_2025\processed\he\he_trades_tagged_2025-06.parquet")
print("Trades columns:", t3.column_names)
print("Trades rows:", t3.num_rows)
