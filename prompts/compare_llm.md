Read a Hinglish message sent to the support chat of an online shopping or delivery app. Return the
customer's intent and the details they mention.

## Intent
Choose exactly one:
{intents}

1. If the customer asks for a specific action, choose that, even if they also describe a problem.
2. If they ask for two things, choose the one they mention first.
3. If they only describe a problem, choose the problem. General requests like "please check karo" or
   "jaldi karo" don't count as asking for an action.

## Details
Include one only when the message mentions it, copied exactly, including spelling mistakes:
- item: the product ordered, without quantities. Not vague words like order, parcel, saman or size.
- received: a different product or colour that came instead. Not for broken or missing items.
- shop: name of the shop, app or restaurant
- time: how long, or when. Keep "pehle" ("5 din pehle"); leave out "se", "late" and "ho gaye".
- amount: money paid, charged or to be returned, with its digits. Not discounts.
- order_id: an order number

## Message
{message}

Return only JSON, with no other text: {"intent": "...", "entities": {"item": "..."}}
Use {} for entities when there are none.
