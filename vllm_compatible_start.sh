#!/bin/bash

# Script vLLM compatible con PyTorch 2.3.1+rocm5.7
# Uso: ./vllm_compatible_start.sh [cpu|rocm]

DEVICE_TYPE=${1:-"rocm"}
MODEL_PATH="./weights/DotsOCR"
HOST="localhost"
PORT="8000"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}=== vLLM Compatible con PyTorch ROCm 2.3.1 ===${NC}"

# Verificar modelo
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Modelo no encontrado${NC}"
    exit 1
fi

# Configurar entorno ROCm
echo -e "${BLUE}Configurando entorno ROCm...${NC}"
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=11.0.0
export PYTORCH_ROCM_ARCH=gfx942

# Configurar según dispositivo
if [ "$DEVICE_TYPE" = "cpu" ]; then
    echo -e "${YELLOW}Modo CPU${NC}"
    export CUDA_VISIBLE_DEVICES=""
    export HIP_VISIBLE_DEVICES=""
    DEVICE_ARGS="--device cpu --max-model-len 2048"
elif [ "$DEVICE_TYPE" = "rocm" ]; then
    echo -e "${BLUE}Modo ROCm GPU${NC}"
    DEVICE_ARGS="--device auto --max-model-len 4096 --gpu-memory-utilization 0.8"
else
    echo -e "${RED}Dispositivo '$DEVICE_TYPE' no válido. Usa 'cpu' o 'rocm'${NC}"
    exit 1
fi

# Verificar PyTorch
echo -e "${BLUE}Verificando PyTorch ROCm...${NC}"
PYTORCH_OK=$(python -c "
import torch
version = torch.__version__
rocm_available = torch.cuda.is_available()
device_count = torch.cuda.device_count()

print(f'PyTorch: {version}')
print(f'ROCm available: {rocm_available}')
print(f'Device count: {device_count}')

if 'rocm' in version.lower():
    print('✓ PyTorch ROCm detectado')
    if rocm_available and device_count > 0:
        print(f'✓ GPU: {torch.cuda.get_device_name(0)}')
    print('OK')
else:
    print('✗ PyTorch ROCm no detectado')
    print('ERROR')
" 2>/dev/null | tail -1)

if [ "$PYTORCH_OK" != "OK" ]; then
    echo -e "${RED}PyTorch ROCm no funciona correctamente${NC}"
    echo -e "${YELLOW}Continuando de todos modos...${NC}"
fi

# Verificar vLLM
echo -e "${BLUE}Verificando vLLM...${NC}"
python -c "
try:
    import vllm
    print(f'✓ vLLM version: {vllm.__version__}')
except Exception as e:
    print(f'✗ vLLM error: {e}')
    exit(1)
" || {
    echo -e "${RED}vLLM no funciona - instala versión compatible${NC}"
    echo "pip install vllm==0.4.2"
    exit 1
}

# Verificar puerto
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo -e "${YELLOW}Puerto $PORT ocupado. ¿Continuar? (s/n)${NC}"
    read -r response
    [[ ! "$response" =~ ^[Ss]$ ]] && exit 1
fi

echo -e "${GREEN}Iniciando vLLM...${NC}"
echo "Modelo: $MODEL_PATH"
echo "Dispositivo: $DEVICE_TYPE"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "Puerto: $PORT"
echo -e "${YELLOW}Presiona Ctrl+C para detener${NC}"
echo ""

# Iniciar vLLM con parámetros compatibles
python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --trust-remote-code \
    $DEVICE_ARGS \
    --tensor-parallel-size 1 \
    --dtype float16 \
    --enforce-eager

echo -e "${GREEN}vLLM detenido${NC}"
