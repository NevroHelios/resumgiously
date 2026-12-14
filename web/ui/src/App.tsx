// Routes. Hash URLs, so FastAPI serves one index.html and needs no route per screen.
import { createHashRouter, Outlet, RouterProvider, ScrollRestoration } from "react-router";
import { Layout } from "./components/Layout";
import { StoreProvider } from "./store";
import Welcome from "./screens/Welcome";
import SetupScreen from "./screens/Setup";
import Resume from "./screens/Resume";
import Chat from "./screens/Chat";
import Matches from "./screens/Matches";
import JobDetail from "./screens/JobDetail";
import Applications from "./screens/Applications";
import ProfileScreen from "./screens/Profile";
import Privacy from "./screens/Privacy";

function Shell() {
  return (
    <Layout>
      <ScrollRestoration />
      <Outlet />
    </Layout>
  );
}

const router = createHashRouter([
  {
    element: <Shell />,
    children: [
      { path: "/", element: <Welcome /> },
      { path: "/setup", element: <SetupScreen /> },
      { path: "/resume", element: <Resume /> },
      { path: "/chat", element: <Chat /> },
      { path: "/matches", element: <Matches /> },
      { path: "/job/:uid", element: <JobDetail /> },
      { path: "/applications", element: <Applications /> },
      { path: "/profile", element: <ProfileScreen /> },
      { path: "/privacy", element: <Privacy /> },
      { path: "*", element: <Welcome /> },
    ],
  },
]);

export default function App() {
  return (
    <StoreProvider>
      <RouterProvider router={router} />
    </StoreProvider>
  );
}
