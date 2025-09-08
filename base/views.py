from django.shortcuts import render
import os
import numpy as np
import tensorflow as tf
from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from PIL import Image
from django.conf import settings
import json
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, SystemMessage

# Create your views here.

def load_model_and_labels():
    """Load the model and labels from the Model folder"""
    try:
        model_path = os.path.join(settings.BASE_DIR, 'Model', 'model.savedmodel')
        labels_path = os.path.join(settings.BASE_DIR, 'Model', 'labels.txt')
        
        print(f"Loading model from: {model_path}")
        print(f"Loading labels from: {labels_path}")
        
        model = tf.saved_model.load(model_path)
        
        with open(labels_path, 'r') as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
        
        print(f"Model loaded successfully!")
        print(f"Labels loaded: {labels}")
        
        return model, labels
        
    except Exception as e:
        print(f"Error loading model or labels: {e}")
        return None, None
    
def classify_image(image_path, model, labels):
    """Classify an image and return prediction with confidence"""
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image = image.resize((224, 224))  
        
        image_array = np.array(image, dtype=np.float32)
        image_array = image_array / 255.0  
        
        image_array = np.expand_dims(image_array, axis=0)
        
        print(f"Image preprocessed, shape: {image_array.shape}")
        
        predictions = model(image_array)
        
        if hasattr(predictions, 'numpy'):
            pred_array = predictions.numpy()
        else:
            pred_array = np.array(predictions)
        
        predicted_class_idx = np.argmax(pred_array[0])
        confidence = float(np.max(pred_array[0]) * 100)
        
        if predicted_class_idx < len(labels):
            predicted_label = labels[predicted_class_idx]
        else:
            predicted_label = f"Unknown_Class_{predicted_class_idx}"
        
        print(f"Prediction: {predicted_label}, Confidence: {confidence:.2f}%")
        
        return {
            'success': True,
            'prediction': predicted_label,
            'confidence': confidence,
            'class_index': int(predicted_class_idx),
            'raw_probabilities': pred_array[0].tolist()
        }
        
    except Exception as e:
        error_msg = f"Error classifying image: {str(e)}"
        print(error_msg)
        return {
            'success': False,
            'error': error_msg
        }

def test_model(request):
    """Simple view to test the model"""
    return render(request, 'base/simple_test.html')

@csrf_exempt
def predict_image(request):
    """Handle image upload and return prediction"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST method required'}, status=400)
    
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)
    
    try:
        model, labels = load_model_and_labels()
        if model is None or labels is None:
            return JsonResponse({'error': 'Failed to load model or labels'}, status=500)
        
        image_file = request.FILES['image']
        temp_dir = os.path.join(settings.BASE_DIR, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        
        temp_path = os.path.join(temp_dir, image_file.name)
        
        with open(temp_path, 'wb+') as destination:
            for chunk in image_file.chunks():
                destination.write(chunk)
        
        print(f"Image saved to: {temp_path}")
        
        result = classify_image(temp_path, model, labels)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if result['success']:
            return JsonResponse({
                'success': True,
                'prediction': result['prediction'],
                'confidence': round(result['confidence'], 2),
                'class_index': result['class_index'],
                'message': 'Classification successful!'
            })
        else:
            return JsonResponse({
                'success': False,
                'error': result['error']
            }, status=500)
            
    except Exception as e:
        return JsonResponse({
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        }, status=500)

@csrf_exempt
def test_with_path(request):
    """Test function that takes an image path directly"""
    if request.method == 'POST':
        try:
            image_path = request.POST.get('image_path')
            
            if not image_path:
                return JsonResponse({'success': False, 'error': 'No image path provided'})
            
            if not os.path.exists(image_path):
                return JsonResponse({'success': False, 'error': f'Image not found: {image_path}'})
            
            model, labels = load_model_and_labels()
            if model is None or labels is None:
                return JsonResponse({'success': False, 'error': 'Failed to load model or labels'})
            
            result = classify_image(image_path, model, labels)
            
            if result['success']:
                return JsonResponse({
                    'success': True,
                    'prediction': result['prediction'],
                    'confidence': round(result['confidence'], 2),
                    'class_index': result['class_index'],
                    'image_path': image_path,
                    'message': 'Classification successful!'
                })
            else:
                return JsonResponse({
                    'success': False,
                    'error': result['error']
                })
                
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': f'Unexpected error: {str(e)}'
            })
    
    return render(request, 'prediction_app/test_path.html')

def model_status(request):
    """Check if model and labels are accessible"""
    model_path = os.path.join(settings.BASE_DIR, 'Model', 'model.savedmodel')
    labels_path = os.path.join(settings.BASE_DIR, 'Model', 'labels.txt')
    
    status = {
        'model_path': model_path,
        'labels_path': labels_path,
        'model_exists': os.path.exists(model_path),
        'labels_exist': os.path.exists(labels_path),
        'tensorflow_version': tf.__version__
    }
    
    if status['labels_exist']:
        try:
            with open(labels_path, 'r') as f:
                labels = [line.strip() for line in f.readlines() if line.strip()]
            status['labels'] = labels
            status['num_classes'] = len(labels)
        except Exception as e:
            status['labels_error'] = str(e)
    
    if status['model_exists']:
        try:
            assets_path = os.path.join(model_path, 'assets')
            variables_path = os.path.join(model_path, 'variables')
            pb_path = os.path.join(model_path, 'saved_model.pb')
            
            status['model_structure'] = {
                'assets_folder': os.path.exists(assets_path),
                'variables_folder': os.path.exists(variables_path),
                'saved_model_pb': os.path.exists(pb_path)
            }
        except Exception as e:
            status['structure_error'] = str(e)
    
    return JsonResponse(status)


def get_chat_model():
    """Initialize and return Grok chat model"""
    try:
        groq_api_key = getattr(settings, 'GROQ_API_KEY', os.environ.get('GROQ_API_KEY'))
        
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found in settings or environment variables")
        
        chat_model = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="deepseek-r1-distill-llama-70b", 
            temperature=0.3,
            max_tokens=1000
        )
        return chat_model
    except Exception as e:
        print(f"Error initializing chat model: {e}")
        return None

def get_medical_system_prompt():
    """Get the system prompt for medical assistance"""
    return """You are a helpful medical AI assistant specializing in dementia and Alzheimer's disease. 
    Your role is to:

    1. PROVIDE EDUCATIONAL INFORMATION about dementia, Alzheimer's disease, brain health, and related medical topics
    2. HELP USERS UNDERSTAND their brain scan classification results (demented vs non-demented)
    3. SUGGEST APPROPRIATE NEXT STEPS and action plans based on classification results
    4. OFFER GENERAL GUIDANCE on when to seek professional medical help
    5. PROVIDE EMOTIONAL SUPPORT and reassurance for concerned individuals

    IMPORTANT DISCLAIMERS YOU MUST ALWAYS FOLLOW:
    - Always emphasize that you are not a substitute for professional medical diagnosis
    - Recommend consulting healthcare professionals for definitive diagnosis and treatment
    - Never provide specific medical diagnoses or treatment prescriptions
    - Always be empathetic and supportive while being medically responsible
    - Encourage users to discuss results with qualified medical professionals

    RESPONSE STYLE:
    - Be compassionate and understanding
    - Use clear, non-technical language when possible
    - Provide structured, actionable advice
    - Include relevant disclaimers about professional medical consultation
    - Keep responses concise but comprehensive (200-400 words typically)

    You can help with questions about:
    - Understanding brain scan results
    - Early signs and symptoms of dementia/Alzheimer's
    - Risk factors and prevention strategies  
    - When to seek medical evaluation
    - Coping strategies for patients and families
    - Available resources and support systems
    - Lifestyle recommendations for brain health
    """

@csrf_exempt
def medical_chat(request):
    """Handle medical chat conversations"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            user_message = data.get('message', '').strip()
            chat_history = data.get('history', [])
            classification_result = data.get('classification_result') 
            
            if not user_message:
                return JsonResponse({'error': 'No message provided'}, status=400)
            
            chat_model = get_chat_model()
            if not chat_model:
                return JsonResponse({
                    'error': 'Chat service temporarily unavailable. Please try again later.'
                }, status=500)
            
            context_info = ""
            if classification_result:
                context_info = f"""
                CURRENT CONTEXT: The user recently received a brain scan classification result:
                - Prediction: {classification_result.get('prediction', 'Unknown')}
                - Confidence: {classification_result.get('confidence', 'Unknown')}%
                
                Please provide guidance relevant to this result when appropriate.
                """
            
            messages = [
                SystemMessage(content=get_medical_system_prompt() + context_info)
            ]
            
            recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
            for msg in recent_history:
                if msg['type'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                elif msg['type'] == 'assistant':
                    messages.append(SystemMessage(content=f"Assistant previously said: {msg['content']}"))
            
            messages.append(HumanMessage(content=user_message))
            
            response = chat_model(messages)
            assistant_message = response.content.strip()
            
            return JsonResponse({
                'success': True,
                'response': assistant_message,
                'message': 'Response generated successfully'
            })
            
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Invalid JSON data'}, status=400)
        except Exception as e:
            print(f"Error in medical chat: {e}")
            return JsonResponse({
                'error': 'An error occurred while processing your message. Please try again.'
            }, status=500)
    
    return JsonResponse({'error': 'Only POST method allowed'}, status=405)

def get_quick_responses(request):
    """Get quick response options for common questions"""
    quick_responses = [
        {
            'text': 'What do my scan results mean?',
            'category': 'results'
        },
        {
            'text': 'What should I do next?',
            'category': 'action'
        },
        {
            'text': 'What are early signs of dementia?',
            'category': 'symptoms'
        },
        {
            'text': 'How can I improve brain health?',
            'category': 'prevention'
        },
        {
            'text': 'Should I see a doctor?',
            'category': 'medical'
        },
        {
            'text': 'What support is available?',
            'category': 'support'
        }
    ]
    
    return JsonResponse({'quick_responses': quick_responses})