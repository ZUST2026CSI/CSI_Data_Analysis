"""
1. 从键盘输入一行课程名称（课程之间以空格分隔），统计每门课程出现的次数，并以字典形式输出统计结果。
2. 编写函数 count_digits(s)，统计并返回字符串 s 中数字字符（0~9）的个数；在主程序中输入字符串，调用该函数并输出数字字符的个数。
3. 从键盘输入若干个整数（同一行，以空格分隔）并存入列表；去除其中重复元素后，按从大到小的顺序输出。
4. 从键盘输入一行英文文本（单词之间以空格分隔），统计每个单词出现的次数，并以字典形式输出统计结果。
5. 编写函数 count_vowels(s)，统计并返回字符串 s 中元音字母（a、e、i、o、u，不区分大小写）的个数；在主程序中输入字符串，调用该函数并输出元音字母的个数。
6. 从键盘输入若干个整数（同一行，以空格分隔）并存入列表；去除其中重复元素后，按从小到大的顺序输出。
7. 从键盘输入一个字符串，判断其首尾字符是否关于字符串中心对称（即从左向右与从右向左读取结果一致）。若满足条件输出 True，否则输出 False。
8. 从键盘输入一个字符串，统计其中出现次数最多的字符（不考虑空格），并输出该字符及其出现次数。
"""
"""line=input().split()
dict={}
for x in line:
    if x in dict:
        dict[x]+=1
    else:
        dict[x]=1
print(dict)"""
"""def count_digits(s):
    for x in s:
        cnt=0
        if x.isdigit():
            cnt+=1
    return cnt
s=input()
print(count_digits(s))"""
"""s=input().split()
list=[]
for x in s:
    if x not in list:
        list.append(x)
list=[int(x) for x in list]
list.sort(reverse=True)
print(list)"""
"""
# 7. 判断字符串是否为回文（正读反读一致）
s = input()              # 从键盘读入一行字符串
print(s == s[::-1])      # s[::-1] 为反转后的串，与原串相等则输出 True
"""
# 8. 统计出现次数最多的字符（不考虑空格）
s = input()                    # 读入字符串
cnt = {}                       # 字典：字符 -> 出现次数
for c in s:
    if c == ' ':               # 忽略空格
        continue
    cnt[c] = cnt.get(c, 0) + 1 # 该字符计数 +1
max_c = max(cnt, key=cnt.get)  # 取出现次数最多的字符
print(max_c, cnt[max_c])       # 输出：字符 次数"""
