from django.db import models

class Document(models.Model):
    id = models.AutoField(primary_key=True)
    title = models.CharField(max_length=100,null=True,blank=True)
    file = models.FileField(upload_to='documents',null=True,blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.id}--{self.title}"
    
    
class Chunk(models.Model):
    id = models.AutoField(primary_key=True)
    documents = models.ForeignKey(Document,on_delete=models.CASCADE,related_name='chat_document')
    content = models.TextField()
    embedding = models.BinaryField()
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.id}--{self.documents}"