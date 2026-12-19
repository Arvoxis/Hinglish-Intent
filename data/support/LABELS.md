# Labelling rules

## Picking the intent

Each message gets exactly one intent.

1. If the person says what they want done, label that.
2. If they ask for two things, label the one they mention first.
3. If they only describe a problem, label the problem.

A request only counts if it says what should happen, like "refund karo". General ones like
"please check karo" don't count, so label the problem.

Example: "blue aaya hai, isko return karna hai" is `return_item`, not `wrong_item`,
because they asked for a return.

Example: "charger kharab hai, badal do ya paise de do" is `exchange_item`, not
`refund_request`, because the exchange comes first.

| Intent | Use when the person |
|---|---|
| `order_status` | asks where the order is, or says it is late |
| `cancel_order` | wants to cancel, or asks how to |
| `change_address` | wants to change the delivery address |
| `wrong_item` | got a different item, and doesn't say what they want done |
| `damaged_item` | got a broken or spoiled item, and doesn't say what they want done |
| `missing_item` | got the order with something missing, and doesn't say what they want done |
| `return_item` | wants to return something, and doesn't ask for a new one |
| `exchange_item` | wants a replacement, or a different size or colour |
| `refund_request` | wants their money back |
| `refund_status` | already asked for a refund and is waiting for it |
| `payment_failed` | has a payment problem, such as money cut but no order |
| `coupon_issue` | has a coupon or offer that isn't working |
| `app_issue` | has a problem with the app or website itself |
| `talk_to_human` | wants a real person |

## Picking the entities

Copy the words exactly as typed, spelling mistakes included. Leave out anything not mentioned.

| Entity | Meaning | Example |
|---|---|---|
| `item` | what was ordered | red color shirt |
| `received` | what came instead | blue |
| `shop` | shop or restaurant | xy shop |
| `time` | how late, or when something happened | 2 din pehle |
| `amount` | money | 500 rs |
| `order_id` | order number (made up, never a real one) | 12345 |
