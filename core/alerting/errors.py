class NotificationError(Exception):
    """Raised when sending a Slack notification fails."""


class PRCommentError(Exception):
    """Raised when posting a GitHub PR comment fails."""
