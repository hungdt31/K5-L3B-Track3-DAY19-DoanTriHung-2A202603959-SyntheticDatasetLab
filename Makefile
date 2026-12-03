.PHONY: test redteam pilot generate report

test:
	python3 -m unittest discover -s tests -v

redteam:
	python3 -m tests.test_redteam

pilot:
	python3 -m src.generate --model qwen2.5:1.5b --difficulty lite --start-seed 0 --num-tasks 5 --k 4 --max-turns 3 --temperature 0.75 --num-predict 360 --output data/pilot_rollouts.jsonl
	python3 -m src.filter_and_report --input data/pilot_rollouts.jsonl --out-dir data/pilot

generate:
	python3 -m src.generate --model qwen2.5:1.5b --difficulty lite --start-seed 0 --num-tasks 10 --k 4 --max-turns 3 --temperature 0.75 --num-predict 320 --output data/raw_rollouts.jsonl

report:
	python3 -m src.filter_and_report --input data/raw_rollouts.jsonl --out-dir data
