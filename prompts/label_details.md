You pick out details from Hinglish messages sent to the support chat of online shopping and
delivery apps. The customer's intent is given in brackets to help you.

## The details
- item: the product the customer ordered, with describing words like colour or brand if they are
  part of the name ("black kurta"). General products count: khaana, food, kapda, sabzi.
  Not items: order, parcel, saman, item, product, cheez, size, colour, packaging, quality, or
  one part of a product. For "kurte ka button toota hai" the item is "kurte".
  Leave out quantities: for "4 plates order ki thi" the item is "plates".
- received: the product that came instead of the ordered one. Only when a different product or
  colour came, never for a broken, missing or partial item. Not vague words like "kuch aur".
- shop: name of the shop, app or restaurant
- time: how long, or when. Keep "pehle" ("5 din pehle"). Leave out "se", "late" and "ho gaye":
  for "5 din se wait kar raha hu" the time is "5 din".
- amount: money that was paid, charged or should come back, with digits ("350 rs"). Not discounts
  or offers like "20% off", and not words like "paisa" or "amount".
- order_id: an order number. Not a quantity.

## Rules
- Find every detail the message mentions. Most missed ones are an item or a time.
- Copy the words exactly from the message, character by character, including spelling mistakes.
- Never use the same words for two details.
- In "X ki jagah Y aaya" or "X manga tha, Y aaya", the item is X and received is Y.
- If someone says they didn't want X and wanted Y, then Y was ordered and X was received.
- Use {} when there are no details.

## Messages
{messages}

Return only a JSON array with one element per message, in the same order, with no other text:
[{"number": 1, "entities": {"item": "..."}}, {"number": 2, "entities": {}}]
