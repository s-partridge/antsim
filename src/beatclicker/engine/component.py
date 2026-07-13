"""
Base class for composable functionality components.

Components are reusable pieces of functionality that attach to other objects
(actors, widgets, etc.). They follow composition over inheritance - an actor
"has a" Broadcaster, not "is a" Broadcaster.

This is NOT Entity-Component-System (ECS). In ECS, components are pure data
and systems provide all behavior. Here, components are self-contained objects
with both data and behavior, owned by other objects.

Classes:
    Component: Base class for composable functionality
"""


class Component:
    """
    Base class for composable functionality components.

    Components attach to owners (actors, widgets) and provide reusable
    functionality. The owner manages component lifecycle by calling set_up()
    after adding and tear_down() before destruction.

    Lifecycle Hooks
    ===============

    :ivar set_up: Called once after component is added to owner
    :ivar tear_down: Called once before owner is destroyed
    """

    def set_up(self) -> None:
        """
        Perform initialization after being added to an owner.

        Override to perform initialization that requires access to the
        owner or other components. Called once after add_component().
        """
        pass

    def tear_down(self) -> None:
        """
        Release resources before owner destruction.

        Override to release resources, unsubscribe from events, etc.
        Called once before the owner is destroyed.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
