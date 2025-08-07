#!/bin/bash
# Desinstalar vLLM corrupto
pip uninstall vllm -y

# Limpiar restos
find /projects/venv-dotsocr -name "*vllm*" -type d -exec rm -rf {} + 2>/dev/null
find /projects/venv-dotsocr -name "*vllm*" -type f -delete 2>/dev/null

# Limpiar cache
pip cache purge

# Verificar que se removió
python -c "import vllm" 2>&1 | grep "No module" && echo "✓ vLLM removido correctamente"
