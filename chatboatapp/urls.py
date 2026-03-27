from django.urls import path
from chatboatapp import views

app_name = 'chatboatapp'

urlpatterns = [
    path("", views.index, name="index"),
    path("upload/", views.upload_document, name="upload_document"),
    path("ask/", views.ask_question, name="ask_question"),
]