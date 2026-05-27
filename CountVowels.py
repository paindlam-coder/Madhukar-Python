#count the number of 'a' in a string
vowel = ['a', 'e', 'i', 'o', 'u',]
word = "Madhukar Paindla hyderabd a e u i a o e e e e e aaa "
count = 0
character = 'a'
for i in word:
    if i == character:
        count += 1
print(count)  