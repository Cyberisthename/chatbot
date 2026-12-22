#!/bin/bash
cd /workspace/jarvis
find neuron/neuron4 neuron/neuron7_compositional neuron/neuron8_callosum neuron/neuron11_understanding chat_rag/knowledge jarvis1_integration/jarvis1 jarvis1_integration/eval/heldout.jsonl jarvis1_integration/eval/questions.jsonl -type f ! -name '*.pyc' ! -path '*/__pycache__/*' ! -path '*/logs/*' -print0 | sort -z | xargs -0 sha256sum
