"""Spaceport Dispatcher console; cache option is wired in the final stage."""

import comparison_table
from dispatcher_console import classify_one


def _short_reason(error):
    """Avoid dumping response bodies or a traceback for expected file failures."""
    return str(error).splitlines()[0][:120] or type(error).__name__


def _run_comparison(read):
    print(
        "This runs 24 messages with each of 5 methods and uses course credit. "
        "Check your balance in the portal."
    )
    print(f"Continuing will replace {comparison_table.RESULTS_PATH} if it exists.")
    while True:
        answer = read("Continue? (y/n): ").strip().lower()
        if answer == "n":
            print("Cancelled")
            return
        if answer == "y":
            try:
                comparison_table.run_and_report()
            except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
                print(f"Comparison unavailable: {_short_reason(error)}")
            return


def _show_saved():
    try:
        rows = comparison_table.read_saved()
        comparison_table.score(rows)
        print(f"Loaded results: {comparison_table.RESULTS_PATH}")
        comparison_table.print_table(rows)
    except FileNotFoundError:
        print("No saved comparison yet.")
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        print(f"Cannot read saved comparison: {_short_reason(error)}")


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
            elif choice == "2":
                _run_comparison(read)
            elif choice == "3":
                _show_saved()
            elif choice == "4":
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
