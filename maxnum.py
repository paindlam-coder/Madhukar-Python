#find the maximum number in a list
numbers = [10, 20, 5, 15, 30]
max_num = numbers[0]
for num in numbers:
    if num > max_num:
        max_num = num
print("The maximum number is:", max_num)