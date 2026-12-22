import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet']:
    nltk.download(resource, quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
TECH_MAP = {
    r'asp\.net': 'aspnet', r'(?<![a-z0-9])c\+\+': 'cplusplus',
    r'(?<![a-z0-9])c#': 'csharp', r'(?<![a-z0-9])\.net(?![a-z0-9])': 'dotnet',
    r'node\.js': 'nodejs', r'react\.js': 'reactjs', r'vue\.js': 'vuejs',
    r'next\.js': 'nextjs', r'ci/cd': 'cicd'
}

def clean_and_normalize(text, strip_llm_header=False):
    text = str(text)
    if strip_llm_header:
        text = re.sub(r"^Here's a professional resume for .*?:\s*", '', text, flags=re.IGNORECASE)
    text = text.replace('\n', ' ').replace('\r', ' ').replace('/', ' ').replace('-', ' ')
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+|\S+@\S+', ' ', text)
    text = text.lower()
    text = re.sub(r'\bpython([a-z]+)\b', r'python \1', text)
    text = re.sub(r'\b([a-z]+)python\b', r'\1 python', text)
    for pattern, replacement in TECH_MAP.items():
        text = re.sub(pattern, replacement, text)
    text = re.sub(r'([a-z]+)([0-9]+)', r'\1 \2', text)
    text = re.sub(r'([0-9]+)([a-z]+)', r'\1 \2', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    cleaned = []
    for token in word_tokenize(text):
        if token in stop_words or len(token) <= 1 or token.isdigit():
            continue
        cleaned.append(token if token == 'ios' else lemmatizer.lemmatize(token))
    return ' '.join(cleaned)
