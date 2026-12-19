You label Hinglish messages sent to the support chat of online shopping and delivery apps.

## Intent
Give each message exactly one intent:
{intents}
- unclear: the message doesn't say enough to choose, or any part of it is nonsense: made-up words,
  or words that don't fit together. Short forms and spelling mistakes are fine.

How to choose:
1. If the customer asks for a specific action, label that, even if they also describe a problem.
2. If they ask for two things, label the one they mention first.
3. If they only describe a problem, label the problem. General requests like "please check karo"
   or "jaldi karo" don't count as asking for an action.

Judge only what the message says. Don't guess what the customer might want.

## Entities
Include one only when the message mentions it:
- item: the specific product that was ordered, not words like "order", "saman" or "product"
- received: what came instead of the ordered item
- shop: name of the shop, app or restaurant
- time: how late something is, or when something happened
- amount: an amount of money
- order_id: an order number

Copy the words exactly from the message, character by character, including spelling mistakes.
Each value is one short piece of the message.

## Messages
{messages}

Return only a JSON array with one element per message, in the same order, with no other text:
[{"number": 1, "intent": "one of the intents above", "entities": {}}]
