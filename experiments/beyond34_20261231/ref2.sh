R=(uv run --offline --with httpx --with numpy python3 -u referee2.py)
$R 2>&1 | tee ref2.log; echo "Second try for calls that ran out of space"; $R 2>&1 | tee -a ref2.log; echo ALLDONE | tee -a ref2.log
