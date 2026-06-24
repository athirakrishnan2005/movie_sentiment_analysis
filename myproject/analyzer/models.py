from django.db import models

class SentimentResult(models.Model):
    review_text = models.TextField()
    predicted_sentiment = models.CharField(max_length=20)
    confidence_score = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.predicted_sentiment