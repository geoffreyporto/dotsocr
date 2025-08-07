#!/bin/bash

# Servidor DotsOCR con Transformers (alternativa a vLLM)
# Uso: ./start_transformers_server.sh [cpu|auto]

DEVICE=${1:-"auto"}
MODEL_PATH="./weights/DotsOCR"
HOST="localhost"
PORT="8000"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}=== Servidor DotsOCR con HuggingFace Transformers ===${NC}"

# Verificar modelo
if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Modelo no encontrado en $MODEL_PATH${NC}"
    exit 1
fi

# Verificar archivo del servidor
if [ ! -f "transformers_server.py" ]; then
    echo -e "${RED}Error: transformers_server.py no encontrado${NC}"
    echo "Crea el archivo desde el código proporcionado"
    exit 1
fi

# Configurar entorno
echo -e "${BLUE}Configurando entorno...${NC}"

if [ "$DEVICE" = "auto" ]; then
    export ROCM_PATH=/opt/rocm-6.4.1
    export HIP_VISIBLE_DEVICES=0
    export HSA_OVERRIDE_GFX_VERSION=11.0.0
    export PYTORCH_ROCM_ARCH=gfx942
    echo "Dispositivo: Auto-detect (GPU si disponible, sino CPU)"
elif [ "$DEVICE" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
    export HIP_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=32
    export MKL_NUM_THREADS=32
    echo "Dispositivo: CPU"
else
    echo "Dispositivo: $DEVICE"
fi

# Verificar dependencias
echo -e "${BLUE}Verificando dependencias...${NC}"
python -c "
required = ['torch', 'transformers', 'flask', 'pillow']
missing = []

for pkg in required:
    try:
        __import__(pkg)
        print(f'✓ {pkg}')
    except ImportError:
        missing.append(pkg)
        print(f'✗ {pkg}')

if missing:
    print(f'Instala: pip install {\" \".join(missing)}')
    exit(1)
else:
    print('✓ Todas las dependencias disponibles')
"

if [ $? -ne 0 ]; then
    echo -e "${RED}Instalando dependencias faltantes...${NC}"
    pip install flask pillow
fi

# Verificar PyTorch
echo -e "${BLUE}Verificando PyTorch...${NC}"
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
if torch.cuda.is_available():
    print(f'✓ GPU disponible: {torch.cuda.device_count()} dispositivos')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
else:
    print('ℹ Solo CPU disponible')
"

# Verificar puerto
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo -e "${YELLOW}Puerto $PORT ocupado. ¿Detener proceso existente? (s/n)${NC}"
    read -r response
    if [[ "$response" =~ ^[Ss]$ ]]; then
        lsof -ti:$PORT | xargs kill -9 2>/dev/null
        sleep 2
    else
        exit 1
    fi
fi

echo -e "${GREEN}Iniciando servidor DotsOCR...${NC}"
echo "Modelo: $MODEL_PATH"
echo "Dispositivo: $DEVICE"
echo "Host: $HOST"
echo "Puerto: $PORT"
echo ""
echo -e "${BLUE}Endpoints disponibles:${NC}"
echo "- POST http://localhost:8000/v1/chat/completions"
echo "- GET  http://localhost:8000/health"
echo "- GET  http://localhost:8000/v1/models"
echo ""
echo -e "${YELLOW}Presiona Ctrl+C para detener el servidor${NC}"
echo ""

# Iniciar servidor
python transformers_server.py \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --device "$DEVICE"

echo -e "${GREEN}Servidor detenido${NC}"
