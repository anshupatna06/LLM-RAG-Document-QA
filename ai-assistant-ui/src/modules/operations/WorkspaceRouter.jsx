
import RequestsPanel from "../../components/hotel/RequestsPanel";
import TasksPanel from "../../components/hotel/TasksPanel";
import StaffTasksPanel from "../../components/hotel/StaffTasksPanel"
import RoomsPanel from "../../components/hotel/RoomsPanel";
import DepartmentsPanel from "../../components/hotel/DepartmentsPanel";
import StaffsPanel from "../../components/hotel/StaffsPanel";
import LocationsPanel from "../../components/hotel/LocationsPanel";
import TaskSchedulesPanel from "../../components/hotel/TaskSchedulesPanel";
import TaskScheduleOccurrencesPanel
  from "../../components/hotel/TaskScheduleOccurrencesPanel";

function OperationsOverview({ association }) {
  return (
    <section className="ops-overview">

      <div className="ops-page-heading">
        <p>OPERATIONS DASHBOARD</p>
        <h1>Overview</h1>

        <span>
          Welcome to your hotel operations workspace.
        </span>
      </div>

      <div className="ops-overview-grid">

        <article className="ops-overview-card">
          <span>BUSINESS</span>
          <h2>{association.business_id}</h2>
        </article>

        <article className="ops-overview-card">
          <span>CLIENT</span>
          <h2>{association.client_id}</h2>
        </article>

        <article className="ops-overview-card">
          <span>ACCESS ROLE</span>
          <h2>{association.role}</h2>
        </article>

        <article className="ops-overview-card">
          <span>IDENTITY TYPE</span>
          <h2>{association.actor_type}</h2>
        </article>

      </div>

      <div className="ops-overview-note">
        <strong>Workspace connected</strong>

        <p>
          Your authenticated workspace is ready.
          Operational modules and their data will be
          integrated as we implement each feature.
        </p>
      </div>

    </section>
  );
}

export default function WorkspaceRouter({
  activeSection,
  association,
}) {
  switch (activeSection) {
    case "overview":
      return (
        <OperationsOverview association={association} />
      );

    case "service_requests":
      return (
        <RequestsPanel
          business={association.business_id}
          client={association.client_id}
          association={association}
        />
      );

      case "tasks":
        return (
          <TasksPanel
            business={association.business_id}
            client={association.client_id}
            association={association}
          />
        );


        case "staff_tasks":
        return (
          <StaffTasksPanel
            business={association.business_id}
            client={association.client_id}
            association={association}
          />
        );

        case "rooms":
        return (
          <RoomsPanel
            association={association}
          />
        );

        case "departments":
        return (
          <DepartmentsPanel
            association={association} 
          />
        );

        case "staff":
          return (
            <StaffsPanel
              association={association}
            />
          );

        case "locations":
          return (
            <LocationsPanel
              association={association}
            />
          );

        case "schedules":
          return (
            <TaskSchedulesPanel
              association={association}
            />
          );


        case "schedule_occurrences":
          return (
            <TaskScheduleOccurrencesPanel
              association={association}
            />
          );

    default:
      return null;
  }
}