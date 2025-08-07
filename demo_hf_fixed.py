import os
if "LOCAL_RANK" not in os.environ:
    os.environ["LOCAL_RANK"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info
from dots_ocr.utils import dict_promptmode_to_prompt

def inference(image_path, prompt, model, processor, device):
    """Función de inferencia adaptada para funcionar sin flash_attn"""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path
                },
                {"type": "text", "text": prompt}
            ]
        }
    ]
    
    # Preparación para inferencia
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    
    # Mover inputs al dispositivo correcto
    inputs = inputs.to(device)
    
    # Inferencia con manejo de errores
    try:
        with torch.no_grad():  # Ahorrar memoria
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=1024,  # Reducido para estabilidad
                do_sample=True,
                temperature=0.1,
                pad_token_id=processor.tokenizer.eos_token_id
            )
    except Exception as e:
        print(f"Error en generación: {e}")
        return None
    
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, 
        skip_special_tokens=True, 
        clean_up_tokenization_spaces=False
    )
    
    print(f"Respuesta: {output_text[0] if output_text else 'Sin respuesta'}")
    return output_text

def get_device_and_dtype():
    """Detectar mejor dispositivo y dtype para el hardware disponible"""
    if torch.cuda.is_available():
        device = "cuda"
        # Verificar si es ROCm o CUDA
        if "rocm" in torch.__version__.lower():
            print("✓ Detectado: PyTorch ROCm")
            dtype = torch.float16
        elif "cu" in torch.__version__.lower():
            print("✓ Detectado: PyTorch CUDA")
            dtype = torch.float16
        else:
            print("? PyTorch desconocido, usando float16")
            dtype = torch.float16
    else:
        print("ℹ Usando CPU")
        device = "cpu"
        dtype = torch.float32  # float32 es más estable en CPU
    
    print(f"Dispositivo: {device}, Dtype: {dtype}")
    return device, dtype

if __name__ == "__main__":
    model_path = "./weights/DotsOCR"
    
    # Detectar dispositivo y dtype apropiados
    device, dtype = get_device_and_dtype()
    
    print(f"Cargando modelo desde: {model_path}")
    
    try:
        # Intentar cargar con flash_attention_2 primero
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="eager",
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else "cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        print("✓ Modelo cargado con flash_attention_2")
        
    except Exception as e:
        print(f"⚠ Flash attention falló: {e}")
        print("Intentando sin flash attention...")
        
        try:
            # Cargar sin flash attention
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                device_map="auto" if device == "cuda" else "cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            print("✓ Modelo cargado sin flash attention")
            
        except Exception as e2:
            print(f"✗ Error cargando modelo: {e2}")
            print("Intentando con configuración mínima...")
            
            # Último intento con configuración mínima
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                device_map="cpu",
                trust_remote_code=True
            )
            device = "cpu"
            print("✓ Modelo cargado en CPU")
    
    # Cargar processor
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print("✓ Processor cargado")
    except Exception as e:
        print(f"✗ Error cargando processor: {e}")
        exit(1)
    
    # Verificar imagen demo
    image_path = "demo/demo_image1.jpg"
    if not os.path.exists(image_path):
        print(f"⚠ Imagen no encontrada: {image_path}")
        print("Creando imagen de prueba...")
        # Crear imagen de prueba si no existe
        from PIL import Image
        import numpy as np
        test_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        os.makedirs("demo", exist_ok=True)
        test_img.save(image_path)
        print(f"✓ Imagen de prueba creada: {image_path}")
    
    print(f"\n=== Iniciando inferencia ===")
    print(f"Imagen: {image_path}")
    print(f"Dispositivo: {device}")
    
    # Ejecutar inferencia para cada prompt
    for prompt_mode, prompt in dict_promptmode_to_prompt.items():
        print(f"\n--- Prompt Mode: {prompt_mode} ---")
        print(f"Prompt: {prompt}")
        
        try:
            result = inference(image_path, prompt, model, processor, device)
            if result:
                print("✓ Inferencia exitosa")
            else:
                print("⚠ Inferencia falló")
        except Exception as e:
            print(f"✗ Error en inferencia: {e}")
            continue
    
    print("\n=== Inferencia completada ===")
