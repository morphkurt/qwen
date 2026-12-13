CC      = cc
CFLAGS  = -O3 -march=native -std=c11 -Wall -Wextra
LDFLAGS = -lm -pthread

PROGRAMS = scalar/qwen qwen2/qwen2 qwen3/qwen3 qwen4/qwen4 qwen3-asr/qwen3_asr agent/agent

all: $(PROGRAMS)

scalar/qwen: scalar/qwen.c
	$(CC) $(CFLAGS) -o $@ $< -lm

qwen2/qwen2: qwen2/qwen2.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

qwen3/qwen3: qwen3/qwen3.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

qwen4/qwen4: qwen4/qwen4.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

qwen3-asr/qwen3_asr: qwen3-asr/qwen3_asr.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

agent/agent: agent/agent.c agent/qwen4.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Docker image for ./agent/agent --tools
sandbox:
	docker build -t qwen-sandbox agent/sandbox/

# q8_dot correctness + throughput microbenchmark (dev tool, not part of `all`)
bench: agent/bench_q8
agent/bench_q8: agent/bench_q8.c
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f $(PROGRAMS) agent/bench_q8

.PHONY: all sandbox bench clean
