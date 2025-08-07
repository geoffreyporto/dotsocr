#!/bin/bash
# Primero encontrar el archivo correcto
VLLM_MAIN=$(find /projects/venv-dotsocr -path "*vllm*" -name "main.py" | grep entrypoints)
echo "Archivo encontrado: $VLLM_MAIN"

# Luego hacer la modificación si el archivo existe
if [ -f "$VLLM_MAIN" ]; then
    sed -i '/from vllm\.entrypoints\.cli\.main import main/a from DotsOCR import modeling_dots_ocr_vllm' "$VLLM_MAIN"
    echo "Modificación aplicada"
else
    echo "Archivo no encontrado"
fi
