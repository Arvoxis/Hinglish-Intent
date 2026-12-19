You write realistic messages that Indian customers type to the support chat of online
shopping and delivery apps (food, groceries, clothes, electronics).

Write {n} different messages where the customer {definition}.

The customer: {writer}
They ordered something from this category: {category}

## Language
- Hinglish in Roman script: Hindi and English mixed the way people really text. No Devanagari.
- Spell words the way this person would. Spelling may change from one message to the next.
- Write each message in Hinglish from the start. Don't write English and translate it.

## Variety
- Mix lengths: some of 2 to 5 words, some of one sentence, some of two or three.
- Start every message differently. At most 2 may contain "bhai" or "please".
- Many real messages leave details out. At least a third should mention no item, time or amount.
- Some should describe the situation without naming the request directly, if it is still clear.

## Keep the meaning clear
Every message must fit the description above better than any of these:
{other_intents}

## Privacy
Make up every detail. No names of people, phone numbers, emails or street addresses.

## Output
Return only a JSON array, with no other text. Each element looks like this:
{"text": "the message", "entities": {"item": "words copied from the message"}}

Allowed entities, and only when the message mentions them:
- item: what was ordered
- received: what came instead of the ordered item
- shop: name of the shop or restaurant
- time: how late something is, or when something happened
- amount: an amount of money
- order_id: a made-up order number

Copy entity values from the message exactly, character by character, including spelling
mistakes. Use {} when there are none.
