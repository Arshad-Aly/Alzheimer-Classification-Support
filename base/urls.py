from django.urls import path
from . import views

urlpatterns = [
    path('', views.test_model, name='test_model'),
    
    path('predict-image/', views.predict_image, name='predict_image'),
    path('test-path/', views.test_with_path, name='test_path'),
    path('model-status/', views.model_status, name='model_status'),

    path('medical-chat/', views.medical_chat, name='medical_chat'),
    path('quick-responses/', views.get_quick_responses, name='quick_responses'),
]