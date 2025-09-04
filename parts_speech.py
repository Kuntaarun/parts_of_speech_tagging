
from nltk.util import ngrams
from nltk.lm import Laplace
from nltk.tokenize import word_tokenize
from nltk.lm.preprocessing import padded_everygram_pipeline

def ngram_smoothing(sentence,n):
    tokens = word_tokenize(sentence.lower())

    train_data,padded_sents = padded_everygram_pipeline(n, [tokens])
    model= Laplace(n)
    model.fit(train_data,padded_sents)
    return model

sentence = input("enter a sentence:")
n = int(input("enter the value of N for N-grams:"))

model = ngram_smoothing(sentence,n)

context = tuple(word_tokenize(sentence.lower())[-(n-1):])if n > 1 else tuple()

next_words = model.generate(3,text_seed=context)
print("next words:",''.join(next_words))