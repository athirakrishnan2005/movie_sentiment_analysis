from django.urls import path
from .views import home_view, AnalyzeSentimentView, GetAllReviewsView

urlpatterns = [
    path('', home_view, name='home'),
    path('api/analyze/', AnalyzeSentimentView.as_view(), name='analyze'),
    path('api/reviews/', GetAllReviewsView.as_view(), name='reviews'),
]