#count the number of 'Vowels' in a string
vowel = ['a', 'e', 'i', 'o', 'u',]
word = "Madhukar Paindla hyderabd a e u i a o e e e e e e aaa "
count = 0
for i in word:
    if i in vowel:
        count += 1
print(count)  