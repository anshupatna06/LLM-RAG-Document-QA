from agent.utils.message_formatter import format_whatsapp_message
from agent.utils.query_classifier import extract_action_quantity, ACTION_INTENTS, detect_action_intent, format_action_item, remove_room_number_from_query





def generate_hotel_actions(
    query,
    route,
    intent=None,
    room_number = None
):

    actions = []

    # ------------------------------------------
    # ACTION INTENT FOUND
    # ------------------------------------------
    intent = detect_action_intent(query)
    

    if route == "action" and intent:
        

        config = ACTION_INTENTS.get(intent)

        if config:

            action_config = config.get("action", {})

            query_for_quantity = remove_room_number_from_query(
                query,
                room_number
            )

            quantity_info = extract_action_quantity(query_for_quantity)

            quantity = (
                quantity_info["quantity"]
                or action_config.get(
                    "default_quantity",
                    1
                )
            )

            unit = quantity_info["unit"]

            item = config["keywords"][0]
            print("ITEM DETECTED IN ACTION: ", item)

            # # Preserve quantity + unit
            # if unit:

            #     # item_text = (
            #     #     f"{quantity} {unit} of {item}"
            #     # )
            #     item_text = format_action_item(intent, quantity, unit)
            #     print("ITEM TEXT INSIDE UNIT: ", item_text)

            # else:

            #     # Handle singular/plural later
            #     item_text = (
            #         f"{quantity} {item}"
            #     )
            item_text = format_action_item(intent, quantity, unit)
            print("FORMATTED ITEM TEXT:", item_text)

            message = (
                action_config
                .get(
                    "message_template",
                    "Please send {item_text} to my room."
                )
                .format(
                    item_text=item_text
                )
            )

            actions.append({

                "label": action_config.get(
                    "label",
                    "Send Request"
                ),

                "type": "whatsapp",

                "request_type": action_config.get(
                    "request_type",
                    intent
                ),

                "room":room_number,

                # 🔥 IMPORTANT:
                # Preserve structured information
                "quantity": quantity,
                "unit": unit,
                "display_text": item_text,

                "message": message
            })

            return actions

    # ------------------------------------------
    # FALLBACK
    # ------------------------------------------
    
    actions.append({

        "label": "Ask on WhatsApp",

        "type": "whatsapp",

        "message": format_whatsapp_message(
            query,
            route
        )
    })

    actions.append({

        "label": "Call Reception",

        "type": "call"
    })

    return actions



