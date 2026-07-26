import subprocess

print("1. Register new student")
print("2. Start attendance")

choice = input("Enter choice: ")

if choice == "1":
    subprocess.run(["python", "add.py"])

elif choice == "2":
    subprocess.run(["python", "attendence.py"])

else:
    print("Invalid choice")