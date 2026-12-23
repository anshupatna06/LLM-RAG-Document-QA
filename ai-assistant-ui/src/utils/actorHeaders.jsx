export function getActorHeaders(association) {
  const actorType = association?.actor_type;

  if (!["staff", "tenant_member"].includes(actorType)) {
    throw new Error("Invalid or missing workspace association.");
  }

  const headers = {
    "X-Actor-Type": actorType,
  };

  if (actorType === "staff") {
    const staffId = association?.staff_id;

    if (
      typeof staffId !== "string" ||
      !staffId.trim() ||
      staffId !== association.actor_id
    ) {
      throw new Error("Invalid or missing Staff association ID.");
    }

    headers["X-Staff-ID"] = staffId;
  }

  return headers;
}













const staffAssociation = {
  actor_type: "staff",
  actor_id: "staff-101",
  staff_id: "staff-101",
};

const staffHeaders = getActorHeaders(staffAssociation);

console.assert(staffHeaders["X-Actor-Type"] === "staff");
console.assert(staffHeaders["X-Staff-ID"] === "staff-101");

const managerAssociation = {
  actor_type: "tenant_member",
  actor_id: "membership-101",
};

const managerHeaders = getActorHeaders(managerAssociation);

console.assert(managerHeaders["X-Actor-Type"] === "tenant_member");
console.assert(!("X-Staff-ID" in managerHeaders));