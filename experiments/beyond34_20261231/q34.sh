cd "$(dirname "$0")"
P=(uv run --offline --with httpx --with pyyaml --with numpy --with scipy python3 -u paid34.py)
echo "Look it up: related against unrelated textbook passages"; $P look
echo "Private re-checks of all splits"; $P recheck
echo "Debates that show who is firm"; $P showfirm
echo EVERYTHING DONE
