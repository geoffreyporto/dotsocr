#!/bin/bash

# Script final para vLLM con ROCm en MI300X
# Uso: ./start_vllm_rocm_final.sh

# Configuración
MODEL_PATH="./weights/DotsOCR"
HOST="localhost"
PORT="8000"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}=== Iniciando servidor vLLM con ROCm para GPU AMD MI300X ===${NC}"

# Configurar variables de entorno ROCm
echo -e "${BLUE}Configurando entorno ROCm...${NC}"
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx942
export VLLM_LOGGING_LEVEL=INFO

# Verificar que el modelo existe
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}Error: No se encuentra el modelo en $MODEL_PATH${NC}"
    exit 1
fi

# Verificar ROCm
echo -e "${BLUE}Verificando ROCm...${NC}"
if command -v rocm-smi >/dev/null 2>&1; then
    echo -e "${GREEN}✓ ROCm disponible${NC}"
    rocm-smi | head -10
else
    echo -e "${RED}✗ ROCm no disponible${NC}"
    exit 1
fi

# Verificar PyTorch ROCm
echo -e "${BLUE}Verificando PyTorch...${NC}"
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
rocm_available = torch.cuda.is_available()
print(f'ROCm available: {rocm_available}')
print(f'Device count: {torch.cuda.device_count()}')

if 'rocm' not in torch.__version__.lower() and 'cu' in torch.__version__.lower():
    print('⚠ WARNING: PyTorch compilado para CUDA, no ROCm')
    print('Ejecuta: pip uninstall torch torchvision torchaudio -y')
    print('Luego: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.1')
elif rocm_available:
    print(f'✓ GPU disponible: {torch.cuda.get_device_name(0)}')
"

# Verificar amdsmi
python -c "
try:
    import amdsmi
    print('✓ amdsmi disponible')
except ImportError:
    print('✗ amdsmi no disponible')
    exit(1)
"

if [ $? -ne 0 ]; then
    echo -e "${RED}Error: amdsmi no disponible${NC}"
    exit 1
fi

# Verificar puerto
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo -e "${YELLOW}Puerto $PORT en uso. ¿Continuar? (s/n)${NC}"
    read -r response
    [[ ! "$response" =~ ^[Ss]$ ]] && exit 1
fi

echo -e "${GREEN}Iniciando servidor vLLM...${NC}"
echo "Modelo: $MODEL_PATH"
echo "Host: $HOST"
echo "Puerto: $PORT"
echo "GPU: AMD MI300X (ROCm)"
echo -e "${YELLOW}Presiona Ctrl+C para detener${NC}"
echo ""

# Iniciar servidor con ROCm
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --trust-remote-code \
    --device auto \
    --max-model-len 4096 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.8

echo -e "${GREEN}Servidor vLLM detenido${NC}"
