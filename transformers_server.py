#!/usr/bin/env python3
"""
Servidor DotsOCR usando HuggingFace Transformers directamente
Compatible con la API de OpenAI para ser drop-in replacement de vLLM
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
from flask import Flask, request, jsonify
import json
import base64
from PIL import Image
import io
import logging
import argparse
from datetime import datetime

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Variables globales
model = None
tokenizer = None
processor = None

def load_model(model_path, device="auto"):
    """Cargar modelo DotsOCR"""
    global model, tokenizer, processor
    
    logger.info(f"Cargando modelo desde: {model_path}")
    logger.info(f"Dispositivo: {device}")
    
    try:
        # Cargar tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        logger.info("✓ Tokenizer cargado")
        
        # Configurar dispositivo
        if device == "auto":
            if torch.cuda.is_available():
                device_map = "auto"
                torch_dtype = torch.float16
                logger.info("Usando GPU (auto)")
            else:
                device_map = "cpu"
                torch_dtype = torch.float32
                logger.info("Usando CPU")
        elif device == "cpu":
            device_map = "cpu"
            torch_dtype = torch.float32
            logger.info("Forzando CPU")
        else:
            device_map = device
            torch_dtype = torch.float16
        
        # Cargar modelo
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map=device_map,
            low_cpu_mem_usage=True
        )
        logger.info("✓ Modelo cargado")
        
        # Intentar cargar processor para imágenes
        try:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            logger.info("✓ Processor cargado")
        except:
            logger.warning("⚠ Processor no disponible, solo texto")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Error cargando modelo: {e}")
        return False

def process_image(image_data):
    """Procesar imagen desde base64"""
    try:
        # Decodificar base64
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convertir a RGB si es necesario
        if image.mode != 'RGB':
            image = image.convert('RGB')
            
        return image
    except Exception as e:
        logger.error(f"Error procesando imagen: {e}")
        return None

@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions():
    """Endpoint compatible con API OpenAI"""
    try:
        data = request.get_json()
        messages = data.get('messages', [])
        temperature = data.get('temperature', 0.1)
        max_tokens = data.get('max_tokens', 512)
        
        if not messages:
            return jsonify({"error": "No messages provided"}), 400
        
        # Extraer contenido del último mensaje
        last_message = messages[-1].get('content', '')
        
        text_content = ""
        image = None
        
        # Manejar contenido mixto (texto + imagen)
        if isinstance(last_message, list):
            for item in last_message:
                if item.get('type') == 'text':
                    text_content = item.get('text', '')
                elif item.get('type') == 'image_url':
                    image_url = item.get('image_url', {}).get('url', '')
                    image = process_image(image_url)
        else:
            text_content = last_message
        
        # Generar respuesta
        if processor and image:
            # Usar processor para texto + imagen
            inputs = processor(text=text_content, images=image, return_tensors="pt")
        else:
            # Solo texto
            inputs = tokenizer(text_content, return_tensors="pt", truncation=True, max_length=2048)
        
        # Mover inputs al dispositivo del modelo
        if hasattr(model, 'device'):
            inputs = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        
        # Generar
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True
            )
        
        # Decodificar respuesta
        response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remover el prompt de la respuesta
        if text_content and response_text.startswith(text_content):
            response_text = response_text[len(text_content):].strip()
        
        # Formato compatible con OpenAI
        response = {
            "id": f"chatcmpl-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "object": "chat.completion",
            "created": int(datetime.now().timestamp()),
            "model": "DotsOCR",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response_text
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": len(inputs.get('input_ids', [0])[0]),
                "completion_tokens": len(outputs[0]) - len(inputs.get('input_ids', [0])[0]),
                "total_tokens": len(outputs[0])
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error en chat completion: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(getattr(model, 'device', 'unknown')) if model else 'none'
    })

@app.route('/v1/models', methods=['GET'])
def list_models():
    """Listar modelos disponibles"""
    return jsonify({
        "object": "list",
        "data": [{
            "id": "DotsOCR",
            "object": "model",
            "created": int(datetime.now().timestamp()),
            "owned_by": "local"
        }]
    })

def main():
    parser = argparse.ArgumentParser(description='Servidor DotsOCR con Transformers')
    parser.add_argument('--model', default='./weights/DotsOCR', help='Ruta del modelo')
    parser.add_argument('--host', default='localhost', help='Host del servidor')
    parser.add_argument('--port', type=int, default=8000, help='Puerto del servidor')
    parser.add_argument('--device', default='auto', help='Dispositivo (auto, cpu, cuda)')
    
    args = parser.parse_args()
    
    # Cargar modelo
    if not load_model(args.model, args.device):
        logger.error("Error cargando modelo. Saliendo.")
        return 1
    
    logger.info(f"Servidor iniciado en http://{args.host}:{args.port}")
    logger.info("Endpoints disponibles:")
    logger.info("- POST /v1/chat/completions")
    logger.info("- GET /health")
    logger.info("- GET /v1/models")
    
    # Iniciar servidor
    app.run(host=args.host, port=args.port, debug=False, threaded=True)

if __name__ == '__main__':
    main()
