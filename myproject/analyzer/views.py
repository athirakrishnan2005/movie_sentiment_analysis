from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import SentimentResult
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'analyzer', 'sentiment_model.joblib')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'analyzer', 'tfidf_vectorizer.joblib')

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

class AnalyzeSentimentView(APIView):
    def post(self, request):
        try:
            review_text = request.data.get('review', '').strip()

            if not review_text:
                return Response(
                    {'error': 'Please provide a review text'},
                    status=status.HTTP_400_BAD_REQUEST
                )

            review_vec = vectorizer.transform([review_text])
            prediction = int(model.predict(review_vec)[0])
            proba = model.predict_proba(review_vec)[0]
            confidence = max(proba)

            sentiment = 'positive' if prediction == 1 else 'negative'

            result = SentimentResult.objects.create(
                review_text=review_text,
                predicted_sentiment=sentiment,
                confidence_score=confidence
            )

            return Response({
                'review': review_text,
                'sentiment': sentiment,
                'confidence': f"{confidence:.2%}",
                'result_id': result.id
            })

        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

class GetAllReviewsView(APIView):
    def get(self, request):
        reviews = SentimentResult.objects.all()
        data = [
            {
                'id': r.id,
                'review': r.review_text,
                'sentiment': r.predicted_sentiment,
                'confidence': f"{r.confidence_score:.2%}"
            }
            for r in reviews
        ]
        return Response(data)

def home_view(request):
    return render(request, 'analyzer/home.html')