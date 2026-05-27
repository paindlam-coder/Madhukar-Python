# pgm with functions
def add_numbers(x,y,z):
    a = x + y
    b = x + z
    c = y + z
    return a, b, c
a, b, c = add_numbers(2, 2, 3)
print(a, b, c)