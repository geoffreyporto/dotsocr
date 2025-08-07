#!/bin/bash

# Script para verificar servidor vLLM y ejecutar demo
# Uso: ./run_demo.sh

# Configuración
HOST="localhost"
PORT="8000"
DEMO_SCRIPT="./demo/demo_vllm.py"

# Colores
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== Verificando servidor vLLM y ejecutando demo ===${NC}"

# Función para verificar si el servidor está corriendo
check_server() {
    echo "Verificando servidor en $HOST:$PORT..."
    
    # Verificar conexión con curl
    if command -v curl >/dev/null 2>&1; then
        if curl -s "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            return 0
        fi
    fi
    
    # Verificar con netcat si está disponible
    if command -v nc >/dev/null 2>&1; then
        if nc -z "$HOST" "$PORT" 2>/dev/null; then
            return 0
        fi
    fi
    
    # Verificar con lsof
    if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0
    fi
    
    return 1
}

# Verificar que el script del demo existe
if [ ! -f "$DEMO_SCRIPT" ]; then
    echo -e "${RED}Error: No se encuentra $DEMO_SCRIPT${NC}"
    exit 1
fi

# Verificar servidor
if check_server; then
    echo -e "${GREEN}✓ Servidor vLLM está corriendo en $HOST:$PORT${NC}"
else
    echo -e "${RED}✗ Servidor vLLM no está corriendo en $HOST:$PORT${NC}"
    echo -e "${YELLOW}Para iniciar el servidor, ejecuta en otra terminal:${NC}"
    echo "./start_vllm_server.sh"
    echo ""
    echo -e "${YELLOW}O manualmente:${NC}"
    echo "python -m vllm.entrypoints.openai.api_server --model ./weights/DotsOCR --host localhost --port 8000 --trust-remote-code"
    exit 1
fi

# Ejecutar demo
echo -e "${GREEN}Ejecutando demo...${NC}"
echo "Comando: python $DEMO_SCRIPT --prompt_mode prompt_layout_all_en"
echo ""

python "$DEMO_SCRIPT" --prompt_mode prompt_layout_all_en

echo -e "${GREEN}Demo completado${NC}"
