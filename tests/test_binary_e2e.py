
# from playwright.sync_api import Page, expect


# def test_chat_application_opens(page: Page):
#     page.goto("http://localhost:5173")

#     # Verify that the page loads and has a title.
#     expect(page).to_have_title(
#         __import__("re").compile(r".+")
#     )


from playwright.sync_api import Page, expect


def test_binary_question_through_browser(page: Page):
    page.goto("http://localhost:5173")

    # 1. Locate the actual chat input.
    message_input = page.locator("input.message-input")
    expect(message_input).to_be_visible()

    # 2. Submit a real question through the browser.
    message_input.fill("Is Wi-Fi available?")
    message_input.press("Enter")

    # 3. Wait until the assistant finishes responding.
    expect(
        page.get_by_text(
            "🤖 Assistant is thinking...",
            exact=True,
        )
    ).to_have_count(0, timeout=30_000)

    # 4. Locate the actual assistant message.
    assistant_messages = page.locator(
        ".assistant.message-list"
    )

    expect(assistant_messages.last).to_be_visible(
        timeout=30_000
    )

    answer = assistant_messages.last.inner_text().strip()
    print(f"\nBrowser received answer: {answer}")

    # 5. Check for a non-empty response and frontend error.
    assert answer, "Assistant returned an empty answer."

    assert (
        "Something went wrong while processing your request."
        not in answer
    )



def test_binary_question_without_documented_evidence(page: Page):
    page.goto("http://localhost:5173")

    message_input = page.locator("input.message-input")
    expect(message_input).to_be_visible()

    message_input.fill("Is a golf course available?")
    message_input.press("Enter")

    # Wait until the assistant finishes responding.
    expect(
        page.get_by_text(
            "🤖 Assistant is thinking...",
            exact=True,
        )
    ).to_have_count(0, timeout=30_000)

    assistant_message = page.locator(
        ".assistant.message-list"
    ).last

    expect(assistant_message).to_be_visible(timeout=30_000)

    answer = assistant_message.inner_text().strip()
    print(f"\nMissing-evidence response: {answer}")

    assert answer, "Assistant returned an empty answer."

    # The document does not establish that a golf course exists.
    # Reject an unsupported definitive availability claim.
    import re

    unsupported_claim = re.search(
        r"\b(?:yes\b.{0,60}\b(?:available|exists|offers?)\b"
        r"|(?:golf course|golf club)\b.{0,40}\b"
        r"(?:is available|is offered|exists|is provided)\b)",
        answer,
        re.IGNORECASE,
    )

    assert unsupported_claim is None, (
        "Assistant made a definitive golf-course availability claim "
        f"without supporting evidence: {answer}"
    )



def test_conditional_airport_pickup_availability(page: Page):
    page.goto("http://localhost:5173")

    message_input = page.locator("input.message-input")
    expect(message_input).to_be_visible()

    message_input.fill("Is airport pickup available?")
    message_input.press("Enter")

    expect(
        page.get_by_text(
            "🤖 Assistant is thinking...",
            exact=True,
        )
    ).to_have_count(0, timeout=30_000)

    assistant_message = page.locator(
        ".assistant.message-list"
    ).last

    expect(assistant_message).to_be_visible(timeout=30_000)

    answer = assistant_message.inner_text().strip()
    print(f"\nAirport pickup response: {answer}")

    assert answer, "Assistant returned an empty answer."
    assert (
        "Something went wrong while processing your request."
        not in answer
    )
