"""Spaceport Dispatcher console; options 2–4 are wired in later stages."""

from dispatcher_console import classify_one


def main(read=None):
    if read is None:
        read = input
    print("Spaceport Dispatcher")
    while True:
        print("1. Classify a message")
        print("2. Run the comparison")
        print("3. Show the saved comparison")
        print("4. Try the local cache")
        print("5. Exit")
        try:
            choice = read("Choice: ").strip()
            if choice == "1":
                classify_one(read=read)
            elif choice in ("2", "3", "4"):
                print("This option is not wired yet.")
            elif choice == "5":
                print("Goodbye!")
                return
            else:
                print("Please choose 1 to 5")
        except EOFError:
            print("Goodbye!")
            return


if __name__ == "__main__":
    main()
