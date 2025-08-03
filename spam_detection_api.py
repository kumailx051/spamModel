"""
Spam & Abusive Content Detection API
Flask API for hosting on PythonAnywhere

Endpoints:
- POST /analyze - Analyze a message for spam and abusive content
- GET /health - Health check endpoint
- GET /info - API information
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
import os
import re
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for web requests

class SpamAbusiveDetector:
    def __init__(self):
        self.spam_model = None
        self.spam_feature_selector = None
        self.spam_model_loaded = False
        
        # Roman Urdu abusive keywords
        self.abusive_keywords = [
            'benchod', 'bhenchod', 'matherchod', 'madarchod', 'pen', 'lun', 'lund', 
            'lora', 'lola', 'lulla', 'choos', 'chod', 'gandu', 'gand', 'gaand', 'phudi', 
            'kus', 'kuss', 'kussa', 'choot', 'chut', 'randi', 'randee', 'dalla', 'kanjar',
            'gashti', 'harami', 'haraamzada', 'kamina', 'kameeni', 'kutta', 'kutti',
            'soor', 'sur', 'tattay', 'tatte', 'bund', 'maa', 'mai', 'teri', 'tere',
            'pain', 'baji', 'behan', 'maan', 'ammi', 'ami', 'yakka', 'yawa', 'yaweya',
            'choda', 'chodna', 'chudna', 'lanti', 'lanat', 'ghasti', 'bondoo', 'bondu',
            'ullo', 'ulloo', 'pata', 'patti', 'dhakkan', 'keera', 'lorey', 'laurday',
            'muth', 'muthal', 'peshab', 'mootar', 'habshi', 'kaala', 'lulmuah', 'lullay',
            'looley', 'gandoo', 'ghando', 'bhadwe', 'bhadwa', 'saala', 'bhosri',
            'maderchod', 'pehan', 'phanchood', 'pehanchod','bharwy','fuckoff', 'fuckyou',
            'bhen ke lode harami kutta', 'randi ki nasal dalla kamina', 'matherchod pen yakka tu',
            'idot','low skills you have','kiss','sex','shadi','boobs', 'pussy','fuck','chutia','pagal',
            'block', 'loser', 'idiot', 'stupid', 'dumb', 'fool', 'moron', 'jerk', 'creep', 'weirdo',
            'bastard','tatty'
        ]
        
        # English spam keywords
        self.spam_keywords = [
            'free', 'win', 'money', 'prize', 'urgent', 'click', 'limited', 'offer',
            'congratulations', 'winner', 'cash', 'million', 'lottery', 'bank',
            'account', 'credit', 'loan', 'deal', 'discount', 'amazing', 'incredible',
            '0334', '0335', '0336', '0337', '0338', '0339', '0340', '0341', '0342', '0343',
            '.com', '.net', '.org', '.co', '.info', '.biz', '.xyz', '.top', '.online', '.site',
            'spam', 'scam', 'phishing', 'clickbait', 'fake', 'fraud', 'hoax', 'offer',
            '0333','free money', 'win big', 'urgent action required', 'limited time offer',
            'go to hell', 'click here', 'act now', 'donate', 'get paid', 'work from home',
            'earn money', 'make money', 'risk-free', 'guaranteed', 'exclusive', 'special promotion', 'act fast', 'don’t miss out',
            'limited supply', 'while supplies last', 'call now', 'order now', 'buy now', 'subscribe', 'trial', 'risk-free', 'no cost', 'no fees',
            '100% free', '100% satisfied', '100% guaranteed', 'no hidden fees', 'no strings attached', 'no purchase necessary',
            'act now', 'limited time', 'dont wait', 'last chance', 'exclusive deal', 'special offer', 'click now', 'buy today', 'order now', 'get it now', 'don’t miss out',
            'limited time only', 'while supplies last', 'act fast', 'dont delay','love'
        ]
        
        self.load_models()
    
    def load_models(self):
        """Load spam classification models"""
        try:
            # Try to load the best model first
            model_files = [
                ('best_spam_classifier.pkl', 'feature_selector.pkl'),
                ('roman_urdu_spam_classifier.pkl', 'roman_urdu_feature_selector.pkl')
            ]
            
            for model_file, selector_file in model_files:
                try:
                    if os.path.exists(model_file) and os.path.exists(selector_file):
                        with open(model_file, 'rb') as f:
                            self.spam_model = pickle.load(f)
                        
                        with open(selector_file, 'rb') as f:
                            self.spam_feature_selector = pickle.load(f)
                        
                        logger.info(f"✅ Loaded spam model: {model_file}")
                        self.spam_model_loaded = True
                        break
                except Exception as e:
                    logger.warning(f"Failed to load {model_file}: {e}")
                    continue
            
            if not self.spam_model_loaded:
                logger.warning("⚠️ No ML model found, using keyword-based detection only")
                
        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")
            self.spam_model_loaded = False
    
    def clean_text(self, text):
        """Clean text for analysis"""
        if not text:
            return ""
        
        text = str(text).lower()
        # Remove excessive punctuation but preserve word structure
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def detect_spam(self, message):
        """Detect spam using ML model or keywords"""
        if self.spam_model_loaded:
            try:
                # Use ML model (simplified feature creation)
                features = self.create_dummy_features(message)
                features_selected = self.spam_feature_selector.transform(features)
                prediction = self.spam_model.predict(features_selected)[0]
                probability = self.spam_model.predict_proba(features_selected)[0]
                confidence = probability[1] if prediction == 1 else probability[0]
                
                return {
                    'is_spam': bool(prediction == 1),
                    'confidence': float(confidence),
                    'method': 'ML Model',
                    'detected_keywords': []
                }
            except Exception as e:
                logger.warning(f"ML model failed, falling back to keywords: {e}")
        
        # Keyword-based spam detection
        cleaned_message = self.clean_text(message)
        detected_spam_keywords = []
        
        for keyword in self.spam_keywords:
            if keyword in cleaned_message:
                detected_spam_keywords.append(keyword)
        
        spam_score = len(detected_spam_keywords)
        is_spam = spam_score > 0
        
        # Calculate confidence based on keyword density
        words = cleaned_message.split()
        if len(words) > 0:
            confidence = min(0.9, (spam_score / len(words)) * 5)
            if is_spam and confidence < 0.6:
                confidence = 0.6
        else:
            confidence = 0.5
            
        if not is_spam:
            confidence = 1 - confidence
        
        return {
            'is_spam': is_spam,
            'confidence': float(confidence),
            'method': 'Keyword Detection',
            'detected_keywords': detected_spam_keywords
        }
    
    def detect_abusive(self, message):
        """Detect abusive content using Roman Urdu keywords"""
        cleaned_message = self.clean_text(message)
        detected_abusive_keywords = []
        
        for keyword in self.abusive_keywords:
            if keyword in cleaned_message:
                detected_abusive_keywords.append(keyword)
        
        abusive_score = len(detected_abusive_keywords)
        is_abusive = abusive_score > 0
        
        # Calculate confidence based on keyword density
        words = cleaned_message.split()
        if len(words) > 0:
            confidence = min(0.95, (abusive_score / len(words)) * 8)
            if is_abusive and confidence < 0.7:
                confidence = 0.7
        else:
            confidence = 0.5
            
        if not is_abusive:
            confidence = 1 - confidence
        
        return {
            'is_abusive': is_abusive,
            'confidence': float(confidence),
            'detected_keywords': detected_abusive_keywords,
            'abusive_score': abusive_score
        }
    
    def create_dummy_features(self, message):
        """Create dummy features for ML model (simplified)"""
        cleaned_message = self.clean_text(message)
        features = {}
        
        # Basic features
        features['text_length'] = len(cleaned_message)
        features['word_count'] = len(cleaned_message.split())
        features['language_encoded'] = 1
        
        # Create dummy TF-IDF features
        for i in range(1997):
            features[f'tfidf_feature_{i}'] = 0.0
        
        # Add keyword-based features
        for word in self.spam_keywords:
            if word in cleaned_message:
                feature_idx = hash(word) % 1997
                features[f'tfidf_feature_{feature_idx}'] = 1.0
        
        return pd.DataFrame([features])
    
    def calculate_combined_risk(self, spam_result, abusive_result):
        """Calculate combined risk assessment"""
        is_spam = spam_result['is_spam']
        is_abusive = abusive_result['is_abusive']
        
        # Determine overall threat level
        if is_spam and is_abusive:
            threat_level = "CRITICAL"
            overall_confidence = (spam_result['confidence'] + abusive_result['confidence']) / 2
            risk_color = "critical"
        elif is_spam or is_abusive:
            threat_level = "HIGH" 
            overall_confidence = max(spam_result['confidence'], abusive_result['confidence'])
            risk_color = "high"
        elif spam_result['confidence'] > 0.3 or abusive_result['confidence'] > 0.3:
            threat_level = "MEDIUM"
            overall_confidence = max(spam_result['confidence'], abusive_result['confidence'])
            risk_color = "medium"
        else:
            threat_level = "LOW"
            overall_confidence = min(spam_result['confidence'], abusive_result['confidence'])
            risk_color = "low"
        
        return {
            'threat_level': threat_level,
            'overall_confidence': float(overall_confidence),
            'risk_color': risk_color,
            'is_harmful': is_spam or is_abusive
        }
    
    def analyze_message(self, message):
        """Perform complete analysis of a message"""
        # Perform spam detection
        spam_result = self.detect_spam(message)
        
        # Perform abusive content detection
        abusive_result = self.detect_abusive(message)
        
        # Calculate combined risk
        combined_result = self.calculate_combined_risk(spam_result, abusive_result)
        
        # Message statistics
        word_count = len(message.split())
        char_count = len(message)
        
        return {
            'message': message,
            'spam_detection': spam_result,
            'abusive_detection': abusive_result,
            'combined_assessment': combined_result,
            'statistics': {
                'character_count': char_count,
                'word_count': word_count,
                'language': 'Mixed (English/Roman Urdu)'
            },
            'timestamp': datetime.now().isoformat(),
            'api_version': '1.0'
        }

# Initialize detector
detector = SpamAbusiveDetector()

@app.route('/status', methods=['GET'])
def server_status():
    """Simple server running status check"""
    return jsonify({
        'server_status': 'running',
        'message': '🚀 Spam Detection API Server is UP and RUNNING!',
        'timestamp': datetime.now().isoformat(),
        'uptime': 'Server is operational'
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'spam_model_loaded': detector.spam_model_loaded,
        'abusive_keywords_count': len(detector.abusive_keywords),
        'spam_keywords_count': len(detector.spam_keywords)
    })

@app.route('/info', methods=['GET'])
def api_info():
    """API information endpoint"""
    return jsonify({
        'api_name': 'Spam & Abusive Content Detection API',
        'version': '1.0',
        'description': 'Detects spam and abusive content in text messages',
        'capabilities': [
            'Spam detection (ML + keywords)',
            'Roman Urdu abusive content detection',
            'Combined risk assessment',
            'Multi-language support'
        ],
        'endpoints': {
            'POST /analyze': 'Analyze message content',
            'POST /batch_analyze': 'Analyze multiple messages',
            'GET /status': 'Server running status',
            'GET /health': 'Health check',
            'GET /info': 'API information'
        },
        'spam_model_status': 'Loaded' if detector.spam_model_loaded else 'Keyword-only',
        'supported_languages': ['English', 'Roman Urdu'],
        'threat_levels': ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
    })

@app.route('/analyze', methods=['POST'])
def analyze_message():
    """Analyze message for spam and abusive content"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'message' not in data:
            return jsonify({
                'error': 'Missing required field: message',
                'example': {'message': 'Your text to analyze'}
            }), 400
        
        message = data['message']
        
        if not message or not message.strip():
            return jsonify({
                'error': 'Message cannot be empty'
            }), 400
        
        # Perform analysis
        result = detector.analyze_message(message.strip())
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error analyzing message: {e}")
        return jsonify({
            'success': False,
            'error': 'Internal server error during analysis'
        }), 500

@app.route('/batch_analyze', methods=['POST'])
def batch_analyze():
    """Analyze multiple messages at once"""
    try:
        data = request.get_json()
        
        if not data or 'messages' not in data:
            return jsonify({
                'error': 'Missing required field: messages',
                'example': {'messages': ['Message 1', 'Message 2']}
            }), 400
        
        messages = data['messages']
        
        if not isinstance(messages, list):
            return jsonify({
                'error': 'Messages must be a list'
            }), 400
        
        if len(messages) > 100:  # Limit batch size
            return jsonify({
                'error': 'Maximum 100 messages per batch'
            }), 400
        
        results = []
        for i, message in enumerate(messages):
            if message and message.strip():
                result = detector.analyze_message(message.strip())
                result['batch_index'] = i
                results.append(result)
        
        return jsonify({
            'success': True,
            'batch_size': len(results),
            'data': results
        })
        
    except Exception as e:
        logger.error(f"Error in batch analysis: {e}")
        return jsonify({
            'success': False,
            'error': 'Internal server error during batch analysis'
        }), 500

@app.route('/', methods=['GET'])
def home():
    """Home endpoint with usage instructions"""
    return jsonify({
        'message': 'Spam & Abusive Content Detection API',
        'version': '1.0',
        'usage': {
            'analyze_single': {
                'method': 'POST',
                'endpoint': '/analyze',
                'body': {'message': 'Your text to analyze'}
            },
            'analyze_batch': {
                'method': 'POST',
                'endpoint': '/batch_analyze',
                'body': {'messages': ['Message 1', 'Message 2']}
            },
            'health_check': {
                'method': 'GET',
                'endpoint': '/health'
            },
            'server_status': {
                'method': 'GET',
                'endpoint': '/status'
            }
        },
        'example_curl': {
            'single': "curl -X POST -H 'Content-Type: application/json' -d '{\"message\":\"Free money click here!\"}' your-api-url/analyze",
            'batch': "curl -X POST -H 'Content-Type: application/json' -d '{\"messages\":[\"Hello world\",\"Free money click here!\"]}' your-api-url/batch_analyze"
        }
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': ['/analyze', '/batch_analyze', '/status', '/health', '/info', '/']
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error'
    }), 500

if __name__ == '__main__':
    # For local development
    app.run(debug=True, host='0.0.0.0', port=5000)
